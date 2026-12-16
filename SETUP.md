# Installation and rollback

Use a private cluster. This change is for text generation on the pinned **native** DeepSeek-V4.1-Flash-1214 model. It does not apply to EXL3, GGUF language-model quantizations, TensorFold or a generic vLLM installation.

## 1. Start from a working stock deployment

Follow the [upstream setup at the release commit](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/docs/setup.md). Use a clean checkout of the release on each host. Keep this patch project in a separate directory. The examples use Bash, Python 3.11+, Docker, the Hugging Face CLI and upstream's `bin/spark`. Run Docker commands only on a build machine you control.

```bash
git clone --branch spark-ds41f-1214 https://github.com/christopherowen/spark-ds41f.git
cd spark-ds41f
test "$(git rev-parse HEAD)" = 585cf27ce4ceaa7bc083a3b6899d7c99daf05406
```

Configure cabling, interface names, node map, paths and the common kernel using the upstream guide. Check `getconf PAGESIZE` on every host. The [ring map](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/config/examples/nodes-ring4.json) and [direct map](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/config/examples/nodes-direct2.json) illustrate the link structure. Substitute your own addresses and interfaces. Test your existing deployment and save the exact configuration you use to start it.

On an idle build host, if the stock image does not already exist, follow upstream's build instructions from that checkout.

```bash
bin/spark build prepare
bin/spark --cluster-config config/cluster.json build image --apply
```

The target is `spark-ds41f:1214`. The build checks the input and output hashes of the files the patch touches. The checks do not authenticate the rest of a third-party container. Build or obtain the parent from a trusted source.

## 2. Prepare the three inputs

| Input | Revision |
| --- | --- |
| [DeepSeek stock](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `8108c1f477ea07125394e8be834696f6f9b13cfe` |
| [Blackfrost FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) | `aa4197369d1c97db667bf5ae2f0cdd40b8489311` |
| [GLP-27](https://huggingface.co/Mike7jaz/DeepSeek-V4.1-Flash-1214-abliterated-cyber-GLP-27-L11-37-a0.65) | `2d1b99f192bb6952767f24bebb1342a8342276c6` |

Keep the official stock snapshot on every node as configured upstream. Download the GLP file into the serving user's default Hugging Face hub on **every** node. The patched runtime requires it. If you use a custom HF cache, make the snapshot and linked blob available in the location upstream expects.

```bash
hf download Mike7jaz/DeepSeek-V4.1-Flash-1214-abliterated-cyber-GLP-27-L11-37-a0.65 \
  glp.deepseek-v41-flash-1214-GLP-27-L11-37-a0.65.gguf \
  --revision 2d1b99f192bb6952767f24bebb1342a8342276c6
```

On **one** staging host, use an existing local Blackfrost snapshot or download the pinned release. The full snapshot is about 510 GB. Allow additional disk for the official checkpoint, temporary downloads, expert packs and JIT caches. The following commands assume this repository is at `$HOME/spark-wob-switch`.

```bash
export SWITCH="$HOME/spark-wob-switch"
export WOB="$HOME/wob-1214"
export BF="$HOME/blackfrost-1214"
hf download Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  --revision aa4197369d1c97db667bf5ae2f0cdd40b8489311 --local-dir "$BF"
python3 "$SWITCH/materialize.py" "$BF" "$WOB"
python3 "$SWITCH/layout.py" "$WOB/extra.safetensors"
```

The extractor reads only local files, verifies the recipe manifest and tensor hashes, and refuses to replace an existing output. It also requires the final file to match a hardcoded digest. It relies on the release manifest for unchanged tensors. It does not rescan both complete models.

Copy **only** the resulting `extra.safetensors` to the same absolute dedicated directory on every serving host. Keep the file and directory under trusted control. Verify on each host.

```bash
printf '%s  %s\n' 59280fabec4e237aeaf4444051675c0e207a9587c8c1f7bb847d4af19f0062de \
  "$WOB/extra.safetensors" | sha256sum -c -
```

## 3. Build an additional image

Run in this repository. Reserve the image tags below for this experiment. Docker reassigns a tag if you reuse it. Keep your original image tag intact.

```bash
cd "$SWITCH"
python3 -B -m unittest -v
docker build --network=none --pull=false -t spark-ds41f:1214-wob1 .
docker run --rm --network=none --entrypoint sha256sum \
  spark-ds41f:1214-wob1 -c /opt/spark-wob/patched.sha256
```

For the direct pair only, build the separate two-rank derivative. The intermediate TP4 image never needs to run inference on a pair.

```bash
docker build --network=none --pull=false -f Dockerfile.tp2 -t spark-ds41f:1214-wob2-test .
docker run --rm --network=none --entrypoint sha256sum \
  spark-ds41f:1214-wob2-test -c /opt/spark-wob/tp2.sha256
```

Build on each host from the same parent, or copy the selected image with upstream `build distribute --tag` or Docker save/load. Run the appropriate hash check on every host. Stop on any mismatch. Do not substitute unreviewed files or regenerate the pins to make a build pass.

## 4. Make a local overlay

Switch back to the **upstream checkout**. Each shell needs `SWITCH` and `WOB` set as above. Generate the configuration on the head. Copy the resulting file and any local base profile to the matching path on all participating hosts. Keep site settings out of version control. The scripts check for the release image and model names. Independently confirm that any site-level snapshot override points at the pinned stock weights.

### Four machines in a ring

Use the upstream `tp4-ring` profile. The standard profile uses 64 KiB pages. For 4 KiB systems, first verify stock inference with a compatible local profile. If that profile directly extends `config/cluster.json` at `tp4-ring`, add `--base config/your-site.local.json` to the command below to preserve its kernel and network settings.

```bash
cd "$HOME/spark-ds41f"
export CFG=config/cluster-wob.local.json
export BASE=http://127.0.0.1:8000/v1
python3 "$SWITCH/overlay.py" --directory "$WOB" --out "$CFG"
```

### Two directly connected machines

Use two directly connected ranks with the two rails on their shared link. Start from the upstream `config/examples/nodes-direct2.json` template and configure `config/nodes-direct2.local.json` on both hosts. Map only the two peers and their local HCAs. Do not launch a second engine on machines already serving another topology.

The experimental pair profile is specific to **4 KiB pages**, with the same kernel release on both machines. It inherits the stock `tp2-direct` disk-backed experts and 262,144-token context. It sets the global pool to 8,300 expert slots per rank, keeps the display carve-out disabled and reserves a 5 GiB startup guard and 3 GiB steady guard. Validate these limits against the available memory on each node. The [upstream TP2 profile](https://github.com/christopherowen/spark-ds41f/blob/585cf27ce4ceaa7bc083a3b6899d7c99daf05406/docs/memory-profiles.md) uses 64 KiB pages and Memory Saver.

Create the separate writable cache directory on each node. Budget about 300 GiB of extra local NVMe space per node for expert packs, Engram tables, compilation caches and temporary files. Actual usage varies. Keep the directory specific to this model and topology. For a site overlay directly extending `config/cluster.json` at `tp2-direct`, add `--base config/your-pair.local.json`.

```bash
cd "$HOME/spark-ds41f"
mkdir -p cache-tp2-1214
git check-ignore -q cache-tp2-1214 || printf '\n/cache-tp2-1214/\n' >> "$(git rev-parse --git-path info/exclude)"
export CFG=config/cluster-wob-pair.local.json
export BASE=http://127.0.0.1:18000/v1
python3 "$SWITCH/overlay.py" --shape tp2-direct --directory "$WOB" --out "$CFG"
```

This profile uses a separate container called `spark-ds41f-trial`. Inspect both ranks during first startup. Packing the local expert cache can take several minutes with no new entries in the engine log. Check `du -sh cache-tp2-1214/*` on each machine before diagnosing a stall.

### Preflight and launch

Run the plan from the head. Keep `--apply` out of the preflight command. The command can exit successfully even if the plan lists errors. Read all of its output.

```bash
bin/spark --cluster-config "$CFG" cluster start --verbose
```

Check the rank count, image, logical link order, local cache, stock model, `/wob:ro` and GLP mounts. The API must bind to loopback. If the endpoint is in use, schedule a maintenance window and drain it first. Stop the old engine with the **original** service manager or original profile. Disable competing automatic restarts for the window. Recheck for a clean preflight with the new profile, then start it.

```bash
bin/spark --cluster-config "$CFG" cluster start --replace --apply
bin/spark --cluster-config "$CFG" doctor --live
curl -fsS "$BASE/models"
python3 "$SWITCH/verify.py" --base-url "$BASE" --stress
```

Upstream may require `--unqualified-shape` for a custom image and `--change-shape` when changing topology. Use these only after reviewing the actual plan. They do not fix an invalid kernel, missing weights, incorrect cabling or a memory shortage. Allow at least the upstream startup window for the first JIT compilation. For a cold start on two nodes, budget at least 30 minutes for packing and compilation. See [validation](VALIDATION.md) before sending traffic.

## Rollback

For one request, just use the stock model ID. To remove the modification, drain the endpoint and stop the patched profile.

```bash
bin/spark --cluster-config "$CFG" cluster stop --apply
```

Start your saved original profile through its normal service manager. Recheck its `/v1/models` and a stock completion before releasing traffic. The original image and checkpoint have been left in place.
