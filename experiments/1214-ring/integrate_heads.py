"""Integrate the upstream full-head prefill experiment with the TP4 WO-B switch."""

import argparse
import hashlib
from pathlib import Path
import subprocess

if not __debug__:
    raise SystemExit("Input checks require assertions")
parser = argparse.ArgumentParser(description=__doc__)
for source in ("base", "site", "upstream", "output"):
    parser.add_argument(source, type=Path)
args = parser.parse_args()
base, site, up = args.base, args.site, args.upstream
files = {
    "model/attention.py": [
        "afd2962039cf3d397f48157a25a6430081f56eb4714b110e26b1fe02cdbae1a7",
        "5fad4b34f81cdc2bfcab51e3618ade08608188308bf646fedf1a6a1441b9b77d",
        "8e51fd7a6dffa2e8d4e105fc77ad3326c147fae6bab2f350066f166b0d49e88d",
        "905f7c1835736bab0c345a315fb97fcd45b4685d455b78b45c80b3cad84850ee",
    ],
    "model/model.py": [
        "261d2ccfa9318b98b2e14c10559f480810efbf82f31de69f45f537a0c5723791",
        "e50711231bc110d0f53559eac3a7aee224434ca7c72180f9318a3e7e275c5f8c",
        "7c69acbf70e32541b3052c7e2378a6501ec3783117b083d1c27d28712a24ccea",
        "e9ea32f984fb896b7adb502964771a7423a8a18d904b2348ef9772063ec59464",
    ],
    "tilelang/attention.py": [
        "b1484dd78408c05410c745ca53d77a83b20d7b3bf563b706beba02b68b0791a2",
        "b1484dd78408c05410c745ca53d77a83b20d7b3bf563b706beba02b68b0791a2",
        "b1d7b2241be9d1b3191d1a9df3c89a73a4e1eb01e37ba78b6b4611fb7e20958b",
        "b1d7b2241be9d1b3191d1a9df3c89a73a4e1eb01e37ba78b6b4611fb7e20958b",
    ],
    "tilelang/gemm.py": [
        "bf6bee8dd743aa4bfd4ddf4c2036b149237cf9105fb16a343224f8c0fcbccf02",
        "bf6bee8dd743aa4bfd4ddf4c2036b149237cf9105fb16a343224f8c0fcbccf02",
        "c3a71a585ea5d5b8369a96e4157f768c4f9fc347bb07e6c3e6f7c579f424da3f",
        "c3a71a585ea5d5b8369a96e4157f768c4f9fc347bb07e6c3e6f7c579f424da3f",
    ],
    "tilelang/wo.py": [
        "645cf235f57f9d3008a47208d20954b5808e4ae355ac46a7857b61d2a5af04e3",
        "a57d95ef29f98b5ad8106f34cf89b32070433a397b76b1ea160edb7cff7f7f5c",
        "9d693a53e547f80de15218e1f3a95d18c4e8dd2eed14df4006d5c1da30ec982b",
        "2aa153ca5213ad699948d19e94a842d50ef66de1d61fdc12dcf732610fe6ba7b",
    ],
}


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def edit(text, a, b):
    assert text.count(a) == 1, a
    return text.replace(a, b)


def merge(rel):
    if files[rel][0] == files[rel][1]:
        return (up / rel).read_text()
    r = subprocess.run(
        [
            "git",
            "merge-file",
            "-p",
            "-L",
            "upstream",
            "-L",
            "base",
            "-L",
            "site",
            str(up / rel),
            str(base / rel),
            str(site / rel),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == int(rel == "tilelang/wo.py"), (rel, r.returncode, r.stderr)
    out = r.stdout
    if rel == "tilelang/wo.py":
        # Keep both sets of fields. Copy the alternate before enable_sp, so
        # only the stock projection allocates complete-head replicas.
        a, b = out.split("<<<<<<< upstream\n")
        c, e = b.split("=======\n")
        f, g = e.split(">>>>>>> site\n")
        assert f.endswith(
            "    def enable_sp(self, rank_groups: tuple[int, ...]) -> None:\n"
        )
        split = "    def enable_sp("
        out = (
            a
            + c.split(split)[0].rstrip("\n")
            + "\n"
            + f.split(split)[0]
            + split
            + c.split(split)[1]
            + g
        )
        out = edit(
            out,
            "            self.sp_full_heads\n            and self.sp_full_a_weight",
            "            self.bf_case == 0\n            and self.sp_full_heads\n            and self.sp_full_a_weight",
        )
    if rel == "model/attention.py":
        out = edit(
            out,
            "from typing import cast",
            "from contextlib import contextmanager\nfrom contextvars import ContextVar\nfrom typing import cast",
        )
        out = edit(
            out,
            "_INDEX_SPLIT_CHECK = False",
            """_INDEX_SPLIT_CHECK = False

# Only the active stock-only SP step can use the replicated stock WO-B.
# Mixed batches keep the existing distributed per-row projection and GLP.
_STOCK_SP = ContextVar("stock_sp_prefill", default=False)


@contextmanager
def stock_sp_prefill(glp):
    eligible = (
        getattr(glp, "bf_case", None) == 0
        and getattr(glp, "step_active", None) is False
        and getattr(glp, "capture_enabled", None) is None
    )
    token = _STOCK_SP.set(eligible)
    try:
        yield
    finally:
        _STOCK_SP.reset(token)
""",
        )
        out = edit(
            out,
            '        """Whether this forward step can run complete-query local SP attention."""',
            '''        """Whether this forward step can run complete-query local SP attention."""
        if not _STOCK_SP.get():
            return False''',
        )
        out = edit(
            out,
            "            if self._can_use_sp_full_heads(sp_rows, swa):\n                return self._forward_sp_full_heads(",
            """            if self._can_use_sp_full_heads(sp_rows, swa):
                if getattr(self, "layer_id", -1) in (0, 2, 14, 19) and not getattr(
                    self, "_stock_sp_logged", False
                ):
                    self._stock_sp_logged = True
                    logger.info("[stock_sp] active layer=%d rows=%d", self.layer_id, sp_rows.num_tokens)
                return self._forward_sp_full_heads(""",
        )
    if rel == "model/model.py":
        out = edit(
            out,
            "from spark_ds41.model.attention import DeepseekV4Attention\n",
            "from spark_ds41.model.attention import DeepseekV4Attention, stock_sp_prefill\n",
        )
        out = edit(
            out,
            """            # SP: attention gathers every row and reduce-scatters its output.
            with sp_prefill.activate(sp_rows), kernels.mxfp8_inputs(x_q):""",
            """            # All layers of a marked SP step keep the original per-row path.
            with sp_prefill.activate(sp_rows), kernels.mxfp8_inputs(x_q), stock_sp_prefill(glp):""",
        )
    assert all(s not in out for s in ("<<<<<<< upstream", ">>>>>>> site"))
    return out


for rel, (a, b, c, expected) in files.items():
    assert sha((base / rel).read_bytes()) == a, rel
    assert sha((up / rel).read_bytes()) == c, rel
    if b != a or (site / rel).exists():
        assert sha((site / rel).read_bytes()) == b, rel
results = {}
for rel, (*_, expected) in files.items():
    content = merge(rel).encode()
    assert sha(content) == expected, rel
    compile(content, rel, "exec")
    results[rel] = content
args.output.mkdir(parents=True, exist_ok=False)
for rel, content in results.items():
    path = args.output / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(content)
    print(sha(content), rel)
