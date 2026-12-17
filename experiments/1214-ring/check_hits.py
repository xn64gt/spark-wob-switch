"""Verify changes in cached token counts from the published per-request data."""

import csv
from collections import Counter
from pathlib import Path


def main():
    with Path(__file__).with_name("cache-hits.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 340 and len({(r["batch"], r["index"]) for r in rows}) == 340
    names = ["warm-fill-200", "warm-fill-300", "warm-fill-400", "warm-32x32k"]
    tally = Counter()
    for row in rows:
        old, new = int(row["original_cached"]), int(row["modified_cached"])
        n = int(row["prompt_tokens"])
        assert 0 <= old <= n and 0 <= new <= n
        if old != new:
            assert row["batch"] in names and 32766 <= n <= 32768
            assert (old, new) == (24576, 32512)
            tally["changed"] += 1
    for name in names:
        batch = [r for r in rows if r["batch"] == name]
        assert len(batch) == 32
        uncached = [
            sum(int(r["prompt_tokens"]) - int(r[k + "_cached"]) for r in batch)
            for k in ("original", "modified")
        ]
        tally["old"] += uncached[0]
        tally["new"] += uncached[1]
        print(name, *uncached)
    assert tally == Counter(old=78451, new=14963, changed=8)
    print("Recomputed tokens across 128 repeats", tally["old"], "->", tally["new"])
    print("Recovered", tally["changed"], "prefixes of 7936 tokens each")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    main()
