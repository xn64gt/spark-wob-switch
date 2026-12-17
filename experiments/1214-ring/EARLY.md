# Reusing early attention layers in a three-mode batch

The [original integration](HEADS.md) disabled full-head prompt processing for an entire step if any request used a different projection or a steering vector. All three modes still use the same projections for the first few layers. The [follow-up patch](early.patch) runs [Christopher Owen’s experimental encoder](https://github.com/christopherowen/spark-ds41f/tree/812e95e95f883b4941a74130f020d8d2c7f5f916/experiments/2026-12-17-prefill-sp-full-heads) over those layers on four GB10s. Each rank handles all 64 attention heads for its share of the prompt tokens. Reviewing [REXL3’s per-rank ownership rules](https://github.com/REXL3/REXL3/blob/b66af58a3c0534c22e279b7d808fac0ca953e5bb/crates/model/src/families/deepseek_v41/tp_arm.rs#L5-L29) led us to check where our existing layout could safely change. This patch contains no REXL3 implementation.

## Why layer 11 is too late

On [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json), encoder layers 8 through 13 reuse index selections from layer 8. The first GLP intervention is at layer 11. If we change layout at 11, a rank that recorded selections only for its own tokens at layer 8 now needs selections for *every* token. Starting the distributed layout at layer 8 keeps the required rows available through layer 13.

| Requests in a prompt-only step | Last eligible layer, zero based | Reason |
|---|---:|---|
| Stock only | 19 | Decoder starts at 20 |
| Any Weightless, including a mix with Blackfrost | 7 | The 8–13 group includes the first GLP hook |
| Blackfrost alone or alongside stock | 13 | The first replacement at 14 starts a new group |

The decision applies to the entire step. It relies on the pinned model layout, the GLP fold hook on layers 11–37, and WO-B replacements starting at 14. The projection itself still checks for a stock selection. Unknown alternate metadata, capture, decode and steps that mix prompt and decode work fall back to the previous distributed path. Cache identities, sampling, draft verification, projection precision and checkpoint files stay unchanged.

## Offline check

Start with an isolated copy of the five-file overlay constructed in [HEADS.md](HEADS.md). Run these commands from this experiment directory. Keep the control tree intact.

```sh
base=./trial-heads/model/attention.py
echo "905f7c1835736bab0c345a315fb97fcd45b4685d455b78b45c80b3cad84850ee  $base" | sha256sum -c -
work=$(mktemp -d)
patch --batch --fuzz=0 --output "$work/attention.py" "$base" early.patch
python3 check_early.py "$work/attention.py"
```

The [check](check_early.py) validates the output digest, exercises the actual step decision and tests 120 simulated row layouts with 40 negative controls. It requires a trusted copy of the source. It cannot confirm numerical equivalence on GPUs.

For a separate test image, substitute the resulting attention file in both the source and installed package on **every** rank. Keep the other four files intact. Repeat [the score comparison](HEADS.md#compare-the-served-distributions) against the stock-only integration. Check for `[early_sp] active stop=8 layer=7` on long Weightless prompts and `stop=14 layer=13` on Blackfrost alone. To revert, restore the original attention file everywhere and restart all four ranks together.

## Status

The encoder is still an upstream experiment. This is a test overlay for the pinned four-node configuration. The [latest release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1214) predates that experiment. In line with [the upstream request](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/AGENTS.md), performance measurements remain private until release.
