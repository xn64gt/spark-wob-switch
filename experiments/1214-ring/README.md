# When a 32K prompt loses 7,936 cached tokens

On four DGX Sparks in a TP4 ring, we found eight requests out of 128 repeated long prompts that each recomputed **7,936 extra tokens**. A five-line local change to cache eviction recovered all eight. We tested the original [DeepSeek-V4.1-Flash-1214 weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) on a local build based on [spark-ds41f-1214](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1214).

Christopher Owen's [hybrid cache work](https://github.com/christopherowen/spark-ds41f/pull/1010) already prioritizes selected checkpoints during eviction. The [1214 implementation](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/experiments/2026-10-26-spark-ds41f-candidate/candidate-83/vllm/0006-Add-worker-mixin-RoCE-fail-stop-guard-KV-cache-zeroi.patch#L424-L466) can give the last full block higher priority than the one a repeat actually needs. For a 32,768-token prompt, reserving 128 tokens for replay and rounding down to a 256-token boundary puts that checkpoint at **32,512**. Lose its sliding-window block and the next usable checkpoint can be **24,576**.

With sparse retention and bounded replay enabled, we give that extra valid endpoint the same eviction priority as the other selected checkpoints. All blocks remain evictable. Older idle prefixes may be displaced sooner.

## Matched local experiment, December 16

We reduced the KV pool from 16.5 to 2.25 GiB per rank to force eviction. Each version ran one sequence of four batches of 32 distinct synthetic documents near 32K tokens each. Each cold batch used fresh cache keys and was immediately repeated. We asked for a short code embedded in each document, with greedy decoding and thinking off.

| Client measurement | Baseline | Local change |
|---|---:|---:|
| Recomputed tokens across four repeats | 78,451 | 14,963 |
| Sum of four repeat completion times | 18.39 s | 8.80 s |
| Final batch, cold, 1,048,646 input tokens | 117.21 s | 117.48 s |
| Final batch, repeat | 7.09 s | 2.37 s |
| Final repeat, median time to first text | 2.03 s | 2.28 s |
| Final repeat, p95 time to first text | 6.78 s | 2.36 s |

The eight affected prompts were 32,766–32,768 tokens long. Output hashes and token counts matched across all 340 paired requests, including smaller probes. The first repeat saved zero tokens. A fresh full-size baseline already repeated the final batch in 2.39 seconds. At full capacity, 48 four-request repeats per version showed a slight median slowdown from 696 to 710 ms. The gain depends on cache history and prompt lengths. This experiment leaves the frequency of those misses in production unknown.

## Reproduce the cache result

[Parsed measurements](cache-hits.csv) contain the prompt and completion lengths, cache hits for the two builds, and one common SHA-256 of the generated text per pair. The comparison retained one digest after checking equality in the paired logs. This export supports the cache arithmetic. It cannot independently establish text equality. No customer prompts or generated text are included.

Run `python3 check_hits.py` for the per-batch totals. To exercise the actual Python cache routines on CPU, start with a trusted copy of the candidate tree after the 1214 integration patches. The running container normally has it at `/opt/spark-ds41f/candidate`. Use the unmodified coordinator as the starting point. Set `ROOT` to the local path of this copy. Run the commands below from this experiment directory.

```sh
work=$(mktemp -d)
patch --batch --output "$work/kv_cache_coordinator.py" \
  "$ROOT/vllm/vllm/v1/core/kv_cache_coordinator.py" replay.patch
python3 test_replay.py "$ROOT" "$work/kv_cache_coordinator.py"
```

The CPU test extracts Python definitions from those sources, checks both coordinator digests and simulates evictions. It uses [32 observed prompt and cache lengths](observed.json) plus 200 cases around alignment boundaries. It models individual requests and synthetic hashes. It cannot verify GPU numerics or predict real hit rates.

### Run the client on a private test server

The [benchmark](bench.py) uses Python 3, `requests`, the three model names in this repository and an isolated endpoint with `/metrics`, `/tokenize` and streaming `/v1/chat/completions`. Set `TOKENIZER_BASE` separately if needed. It sends substantial load and has no system administrator privileges or host protection controls. Use a spare service and monitor host memory, temperature and network errors. The examples only send requests.

```sh
export BASE=http://127.0.0.1:8000
python3 bench.py cache > cache.jsonl
python3 bench.py mixed > mixed.jsonl
```

For a matched comparison, start each arm fresh on the same hardware with the same model, scheduler and KV capacity. Apply the relevant patch to a separate copy in your own test image. Each independent prompt uses a new cache salt. Replays reuse it. Compare prompt counts and output hashes before comparing speed. Workload timings include local HTTP streaming overhead. The client uses idle time between large waves. Our runs waited for temperature thresholds. Different tokenizer revisions, hardware, capacity or cache history can change results.

## Serving a long prompt while someone is already reading

A second experiment asks how long an active response goes silent when three 32K documents arrive together. It uses a 16.5 GiB KV budget per rank and the cache change above in **every** run. We kept the regular 16,192-token limit for solo work. While a runnable answer has already produced at least eight tokens, a smaller cap applies across all prompt work in a scheduler step. The existing lower caps at very deep contexts still take priority. This targets active streams and typically leaves our short, five-token lookups alone. A step that has already started finishes as usual.

[Earlier work by m-naoki-m](https://github.com/christopherowen/spark-ds41f/pull/1150) already explored an 8,192-token cap on a switched cluster. [Owen's scheduler plan](https://github.com/christopherowen/spark-ds41f/blob/759419e964f76b9df154a9828ebe1dd3760687a4/TODO.md#L505-L531) also discusses smaller prompt steps. Our additions are a committed-output threshold, a check for padded speculative requests and a comparison on a direct-cabled 1214 ring with the three-mode server.

### The cost of smoother streaming

Start one greedy 512-token answer, then inject three independent fresh 32K lookups 850 ms after request launch. Time the gaps between visible content events in the original stream. For each burst, also measure the slowest incoming prompt's time to first text from its own launch and total wall time from the original launch. Each column below is a median across waves.

| Active-stream prompt cap | Worst visible pause | Slowest new request to first text | Whole burst |
|---|---:|---:|---:|
| Original, 16,192 | 1.722 s | 11.956 s | 15.296 s |
| 4,096 | 0.654 s | 15.919 s | 17.956 s |
| 8,192 | 1.049 s | 12.854 s | 15.854 s |

We prefer 8,192 for mixed work. In a second test with eight ongoing answers spanning all three modes and one 33,510-token target prompt, the median worst pause fell from 1.863 to 1.080 seconds, and the incoming wait rose from 4.663 to 5.450 seconds. Solo and decode-only throughput stayed close. This is a trade of incoming latency for smoother output. The metric depends on client buffering and stream chunk boundaries.

[Wave data](mixed.csv) includes all four runs in order, with three bursts per run. We pooled the original settings before and after the two trials, giving six control bursts and three per candidate. The measurements include local gateway overhead. A fresh cache salt prevents cross-run prefix reuse. All 223 responses per run matched the original run in text hash, mode, length and finish reason. Each cap had one boot. This sample cannot establish a precise tail distribution or general model equivalence.

### Applying and testing the scheduler change

[stream.patch](stream.patch) contains the 8,192-token change and the padding fix. The two timed exploratory runs used the same policy without the padding fix. The CPU reproducer shows why it matters. When a one-token request is padded to six rows, a later step-wide budget check can leave only one to five rows. The guard defers the entire padded request. It changes no weight or sampling calculation.

Apply this patch to a scratch copy of the integrated 1214 source tree. The tests check the original digests and exercise scheduler functions from both copies. The service must actually import the modified files. In images with a separate installed copy of the Spark package, both copies need to agree. The trial used aligned prompt chunks, asynchronous scheduling, five speculative tokens, 32 sequences and `--prefill-yield short`.

```sh
trial=$(mktemp -d)
cp -a "$ROOT/." "$trial/"
patch --batch -d "$trial" -p1 < stream.patch
python3 test_stream.py "$ROOT" "$trial"
```

To test the 4,096 variant, change only the two new calls to `min(base_threshold, 8192)` in a separate copy. The included CPU test targets 8,192.

## Stock-only attention

A [separate integration and probability check](HEADS.md) lets an experimental full-head encoder coexist with stock, Weightless and Blackfrost on one TP4 engine. We kept the distributed path for every step carrying an alternate mode.

## Credits and scope

The independent experiment changes are provided under the repository's Apache 2.0 license. The [repository notice](../../NOTICE) credits the Spark and vLLM authors. Third-party weights and code remain under their respective licenses. These experiments have no upstream endorsement and include no checkpoint files.
