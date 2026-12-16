# Spark WO-B Switch

Serve stock DeepSeek-V4.1-Flash-1214 and Blackfrost FP8 on the **same DGX Spark engine**. Set the OpenAI `model` field on each request. Both kinds of request can be in flight together. Switching takes no restart, checkpoint reload or global toggle.

Blackfrost changes the output projection called WO-B in 26 attention layers. This project keeps the original checkpoint and loads just those 26 replacement matrices and their 26 scales. The extra file is **1,091,592,192 bytes**. Each of four ranks holds about 260 MiB of extra tensor data. Allocator, graph and temporary buffer costs are additional.

| Request model | Computation |
| --- | --- |
| `deepseek-v4.1-flash` | Official weights. Use this by default. |
| `deepseek-v4.1-flash-blackfrost` | Select the Blackfrost FP8 weights and scales at layers 14–39. |
| `deepseek-v4.1-flash-weightless` | Stock weights with the separate GLP-27 activation vector at 0.65. |

## Try it

After [installation](SETUP.md), use the server on the head node. For a two-node setup use port `18000` in place of `8000`. This example alternates stock, Blackfrost and stock in one process.

```sh
export BASE=http://127.0.0.1:8000/v1
for variant in '' '-blackfrost' ''; do
  curl -fsS "$BASE/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4.1-flash'"$variant"'","messages":[{"role":"user","content":"Explain why the sky is blue in one sentence."}],"max_tokens":512}'
  echo
done
```

No custom gateway is required. Use the model ID alone. Keep the server private. Anyone with access to the endpoint can choose any advertised model. For a shared service, authorize model IDs before forwarding requests.

## Hardware status

| Setup | Evidence |
| --- | --- |
| Four GB10 machines, switchless TP4 ring | Tested on hardware. The three modes matched separate runs on a small deterministic test set. Concurrent and cached probes passed. |
| Two GB10 machines, direct TP2 link | Tested on hardware, experimental 4 KiB profile. All three modes passed switching, cache and concurrent checks. Scores differed from TP4. |

Both profiles use the native 1214 checkpoint and the [spark-ds41f 1214 release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1214). The hardware checks cover 128 GB GB10 systems with 4 KiB pages and dual-rail ConnectX-7 links. Upstream qualifies its own configurations separately. See [validation and limits](VALIDATION.md).

## Why this works

```mermaid
flowchart TD
    A["OpenAI request · model ID"] --> B["Select mode and prefix-cache key"]
    B --> C["One batch · shared checkpoint"]
    C --> D["Layers 14–39 · attention output"]
    D --> E["Stock or GLP rows · original WO-B"]
    D --> F["Blackfrost rows · replacement WO-B"]
    E --> G["Select rows before communication"]
    F --> G
    G --> H["Continue shared computation"]
```

* The server derives the mode from the model ID and strips client-supplied internal selectors. The first prefix-cache block includes a mode-specific key, inherited through the block hash chain. Requests with identical text can reuse prefixes within their mode.
* Each rank reads the input-column partition for its **logical attention shard**. The file hash, tensor names, shapes, dtypes and local partition sizes are checked. No filesystem path comes from the request.
* The engine distinguishes stock, GLP-capable, Blackfrost-only and mixed Blackfrost graph cases. A uniform batch runs the appropriate projection once. A mixed batch computes both projections where required and selects the correct rows before the collective. This costs additional work. The row mask follows token compaction and sequence-parallel prefill.
* Other layers, experts and the original checkpoint remain shared. GLP and Blackfrost are distinct request choices. This implementation uses the upstream GLP request and graph machinery, so the pinned GLP file is required even for a two-name client.

## Where this fits

Shared-base inference has prior work. [DeltaZip](https://dspace.mit.edu/entities/publication/eed53ae7-c5f1-4272-841b-2a02607b9079) serves multiple fine-tuned models using compressed changes. [spark-ds41f](https://github.com/christopherowen/spark-ds41f) already supports per-request GLP steering. [Mia’s AI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) documents choosing stock or Blackfrost at startup with `DERISKED`.

The contribution here is **request-level selection of the actual replacement FP8 projections** on this Spark runtime. It includes mixed batches and checks for wrong-mode cache reuse. It is specific to the pinned 1214 pair. Applying the same assumption to a different fine-tune can silently give incorrect answers if other tensors changed.

See [SETUP.md](SETUP.md) for installation and rollback, [VALIDATION.md](VALIDATION.md) for the checks and [NOTICE](NOTICE) for attribution. Code is [Apache-2.0](LICENSE). Model files remain subject to their own terms.
