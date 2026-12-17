# Keeping the three modes separate during full-head prefill

**Follow-up experiment.** [Reuse the early layers shared by all active modes](EARLY.md) extends the stock-only integration below. It switches layouts at an index source boundary.

[Christopher Owen's experimental encoder](https://github.com/christopherowen/spark-ds41f/tree/812e95e95f883b4941a74130f020d8d2c7f5f916/experiments/2026-12-17-prefill-sp-full-heads) runs all attention heads for a subset of prompt tokens per Spark. The [independent ring comparison](https://github.com/christopherowen/spark-ds41f/issues/1432) describes the related approach in ds41-fast. Credit for the encoder implementation belongs upstream.

The integration problem is that the replicated projection contains **stock** weights. Blackfrost replaces that projection in 26 layers. Dispatching an alternate request through the new stock-only path would give the wrong model, even if the server returned a normal-looking answer.

[Our integration script](integrate_heads.py) keeps the upstream arithmetic and restricts the new route to eligible stock-only prompt processing. It wraps the attention call in a context-local flag that defaults to false and resets on exit. Blackfrost, GLP and mixed-mode steps keep the existing distributed projection. WO-B checks the Blackfrost selection again. Decode, mixed prompt and decode steps, and unsupported shapes use the previous path. The extra in-memory copies cost memory on every rank. No new checkpoint, altered quantization or expert selection is involved.

## Reconstruct the five files offline

Use the two upstream revisions below and a candidate source tree with this repository's four-node WO-B patch applied. Use a trusted source tree. The script runs Git's three-way file merge, verifies the source and result digests, and writes only to a new directory. Run from the experiment directory.

| Variable | Directory |
|---|---|
| `BASE_SRC` | `packages/spark_ds41/spark_ds41` in [the 1214 release](https://github.com/christopherowen/spark-ds41f/tree/585cf27ce4ceaa7bc083a3b6899d7c99daf05406) |
| `SITE_SRC` | `spark_ds41/spark_ds41` in the prepared four-node [WO-B build](../../SETUP.md) |
| `NEW_SRC` | `packages/spark_ds41/spark_ds41` in [the experimental commit](https://github.com/christopherowen/spark-ds41f/tree/812e95e95f883b4941a74130f020d8d2c7f5f916) |

```sh
python3 integrate_heads.py "$BASE_SRC" "$SITE_SRC" "$NEW_SRC" ./trial-heads
```

The output is a partial source overlay for a separate test build. Keep both source and installed package copies consistent on all ranks. Retain the original working image. This repository does not distribute that image or upstream weights. Test on an isolated server before use. An import working successfully does not prove the fast path ran. Check the engine's `[stock_sp] active` records, including layers 14 and 19, and confirm the three model IDs still behave independently.

## Compare the served distributions

Use the [benchmark client prerequisites](README.md#run-the-client-on-a-private-test-server). Run the first pair on a control server. On a fresh candidate server run the second pair against the saved references.

```sh
python3 verify_heads.py --natural > natural.json
python3 verify_heads.py > fixed.json

python3 verify_heads.py --natural --reference natural.json
python3 verify_heads.py --reference fixed.json
```

Each suite compares the top five log probabilities at every generated position. The natural suite accepts an end-of-sequence token. The fixed suite requests exactly 32 positions per probe. Each uses 4K and 32K targets in stock, Weightless and Blackfrost modes with cold, warm and concurrent requests. A separate 128K stock probe runs cold and warm. These are the same twenty probes in both suites. They share text across modes and check cache isolation. Keep any output files separate from the package.

Both suites matched the local 1214 control, including 303 natural positions and 640 forced positions. These tests overlap and cannot prove general numerical equivalence. The fast path is an upstream experiment. The scheduler and cache timing tables in [the main write-up](README.md) use the released encoder throughout.

To roll back an experimental build, switch all ranks to the previous image and remove all five overlay files from its mount configuration. Restart together and repeat both score comparisons.
