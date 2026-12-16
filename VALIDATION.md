# What to verify

Run these on the head, using the URL for your topology. The probes use the OpenAI-compatible completions API, top-five log probabilities and vLLM prompt-cache statistics. If needed, set `SPARK_API_KEY` in the environment. For timing comparisons, keep other traffic low.

```bash
python3 -B -m unittest -v
python3 verify.py --base-url "$BASE"
python3 verify.py --base-url "$BASE" --stress
python3 latency.py --base-url "$BASE" --rounds 6 --lines 12
```

## What each check establishes

1. **File integrity.** The parent and patched hash lists cover the affected Python files. The extracted file must match the pinned digest. `layout.py` checks every row in all 52 tensors. Concatenating adjacent TP4 input-column slices yields the candidate TP2 halves. The layout check alone cannot qualify a runtime.
2. **Routing.** The basic probe checks the three model IDs and alternates stock, Blackfrost, GLP, Blackfrost and stock. It requires repeatable first-token distributions on three prompts, distinct distributions across modes and an unchanged stock result if internal flags arrive in a request. A server that just echoes different names fails.
3. **Independent reference.** On TP4, add `--strict` to compare every returned top-five token and log probability against `reference.json`. These samples came from separate runs using the official checkpoint, GLP and the materialized Blackfrost checkpoint. The prompts are in `verify.py`. Floating-point reductions can differ across topologies or engine revisions. Diagnose disagreements before accepting a new baseline. Exact agreement on three prompts cannot prove identical behavior on every input.
4. **Batching and cache isolation.** The stress probe uses a fresh long prefix. Each mode must first report zero cached tokens, then reuse its own prefix. Concurrent requests with independent cache salts must stay cold. It compares up to 24 positions against the corresponding isolated output. Concurrency exercises scheduling without guaranteeing that any specific pair of requests shares a GPU kernel.
5. **Switching latency.** Each timing round uses a new prefix and rotates the starting model. It reports medians for first visits, consecutive repeats, and returns to a model after another model ran. The timer ends at the first nonempty streamed text. It includes scheduling, prefill, network and decoding. The difference between medians is not an isolated switching cost. Use `--lines 900` separately to see the effect of a longer history.

## Hardware validation

### Four Sparks

With the 4 KiB `tp4-ring` profile, all 15 patched file hashes matched on each of the four hosts. All nine top-five distributions matched the separate-run references exactly. Cold, warm, mixed and repeated-request checks passed. Both stock and Blackfrost handled chat completions by model name. No service restart occurred between model selections.

### Two Sparks

The experimental `tp2-direct` profile served all three model IDs on two directly connected Sparks with 4 KiB pages. The configuration allows 262,144 tokens, four sequence slots and a 3 GiB KV pool. The tests did not exercise the full context window.

* Each rank held 545,792,000 bytes of replacement matrix and scale data. Allow for local expert packs, Engram tables and just-in-time compilation during a cold start. See the [storage and startup guidance](SETUP.md).
* The three IDs passed the repeated-switch and distinct-distribution tests. Stock, Blackfrost, GLP and stock again all returned the requested numeral in a simple chat test. The stress test passed cold cache separation, warm reuse and concurrent uncached requests.
* The most likely first token matched the TP4 sample in all nine cases. None of the nine complete top-five probability tables matched TP4 exactly. The two-node comparison lacks a separate full Blackfrost checkpoint run. This establishes per-request operation and repeatability within this configuration. It does not establish identical scores across topologies or broad quality parity. Use the default and stress probes on this pair. Reserve `--strict` for comparison to the TP4 references.
* The compiler produced warnings including a possible read before initialization of a buffer named `best`. The cause remains unresolved. Both ranks completed graph capture and passed the serving probes. Keep this configuration experimental and check inputs that matter to your workload.

## Boundaries

The sample tests cover text completions and routing. They establish neither general model quality nor any guarantee about refusal behavior. Evaluate your own data and safety requirements before using an alternate model. A different set of modified layers, tokenizer, quantization, tensor packing, speculative configuration or engine version needs a fresh analysis. This patch has no claim of support for pipeline parallelism, arbitrary adapters or other checkpoints.
